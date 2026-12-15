################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

"""Direct Hessian pair geometry, acoustic sum rule and conservative force derivatives."""

from typing import List, Tuple

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true

from tace.dataset.neighbour_list import get_neighborhood
from tace.dataset.quantity import hessian_pair_indices


class AcousticSumRule(torch.nn.Module):
    """Remove the three rigid translations from a symmetric Cartesian Hessian.

    Examples
    --------
    >>> h = torch.tensor([[4., -1.], [-1., 2.]])[:, :, None, None] * torch.eye(3)
    >>> AcousticSumRule()(h)[:, :, 0, 0]
    tensor([[ 2., -2.],
            [-2.,  2.]])
    """

    def forward(
        self, hessian: torch.Tensor, data: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Project the Hessian independently for each structure.

        Parameters
        ----------
        hessian : torch.Tensor
            Symmetric blocks in eV/Å², shaped ``(..., N, N, 3, 3)``, or
            ``(sum_g N_g**2, 3, 3)`` in row-major atom-pair order with ``data``.
        data : dict of torch.Tensor, optional
            Packed graph metadata: atom offsets ``ptr``, node-to-graph indices
            ``batch``, and ordered atom pairs ``direct_hessian_pair_index``.

        Returns
        -------
        torch.Tensor
            Blocks of the same shape, with zero sums along both atom axes.
        """
        if data is None or statically_known_true(data["ptr"].numel() == 2):
            blocks = hessian
            if data is not None:
                n = data["batch"].numel()
                blocks = hessian.reshape(n, n, 3, 3)
            rows = blocks.mean(dim=-3)
            offset = rows - 0.5 * rows.mean(dim=-3, keepdim=True)
            return (
                blocks - (offset.unsqueeze(-3) + offset.mT.unsqueeze(-4))
            ).reshape_as(hessian)

        ptr, batch = data["ptr"], data["batch"]
        source, target = data["direct_hessian_pair_index"]
        counts = (ptr[1:] - ptr[:-1])[batch].to(hessian.dtype).view(-1, 1, 1)
        rows = (
            hessian.new_zeros((batch.numel(), 3, 3)).index_add_(0, source, hessian)
            / counts
        )
        totals = hessian.new_zeros((ptr.numel() - 1, 3, 3)).index_add_(0, batch, rows)
        # For symmetric H the column means are the transposes of the row means.
        offset = rows - 0.5 * totals[batch] / counts
        return hessian - (offset[source] + offset[target].mT)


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


# Conservative Hessians from force derivatives.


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
