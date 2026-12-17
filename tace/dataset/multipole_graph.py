################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""Overlapping atom-centered supports and reciprocal modes for multipole transport."""

import torch

FMM_INPUTS = (
    "fmm_node_shifts",
    "fmm_node_leaf_cluster_edges",
    "fmm_modes",
    "fmm_leaf_cluster_mode_edges",
)


class MultipoleCollater:
    """Prepare multipole indices in data-loader workers before device transfer."""

    def __init__(self, collate, cutoff):
        self.collate = collate
        self.cutoff = cutoff

    def __call__(self, samples):
        batch = self.collate(samples)
        batch.update(multipole_graph(batch, self.cutoff))
        return batch


def reduce_rows(values, index, size):
    return values.new_zeros((size, *values.shape[1:])).index_add_(0, index, values)


def translate(images, cells, batch):
    return torch.bmm(images[:, None], cells[batch]).squeeze(1)


@torch.no_grad()
def image_offsets(cells, inverse):
    gram = cells @ cells.mT
    skew = gram - torch.diag_embed(gram.diagonal(dim1=1, dim2=2))
    active = (skew.abs() > 1e-10).any((1, 2)) & inverse.ne(0).any((1, 2))
    if not active.any():
        return None
    # Triangularize in reverse order so ties retain the original lexicographic order.
    axes = torch.linalg.qr(cells.flip(1).mT).Q.flip(2)
    return axes, cells @ axes, active


def closest_images(remainder, cells, graph, axes, triangular):
    """Find the closest lattice shifts by enumerating a sphere for each pair."""
    if not len(graph):
        return remainder
    projected = translate(remainder, axes, graph)
    residual = projected
    for k in range(3):
        basis = triangular[graph, k]
        step = (residual[:, k] / basis[:, k]).round()
        residual = residual - step[:, None] * basis

    # A rounded triangular solve bounds the exact search, even for skewed cells.
    scale = cells.square().sum((1, 2))[graph] + remainder.square().sum(1)
    budget = residual.square().sum(1) + 64 * torch.finfo(cells.dtype).eps * scale
    owner = torch.arange(len(graph), device=graph.device)
    shifts = remainder.new_zeros(remainder.shape)
    for k in range(3):
        basis = triangular[graph[owner], k]
        center = projected[:, k] / basis[:, k]
        width = budget.clamp_min(0).sqrt() / basis[:, k].abs()
        low = (center - width).ceil()
        counts = ((center + width).floor() - low + 1).long().clamp_min(0)
        rows = torch.repeat_interleave(counts)
        offset = torch.arange(len(rows), device=graph.device)
        step = low[rows] + (offset - (counts.cumsum(0) - counts)[rows])
        owner = owner[rows]
        shifts = shifts[rows]
        shifts[:, k] = step
        if k < 2:
            projected = projected[rows] - step[:, None] * basis[rows]
            budget = budget[rows] - projected[:, k].square()

    delta = remainder[owner] - translate(shifts, cells, graph[owner])
    d2 = delta.square().sum(1)
    best = d2.new_full((len(graph),), torch.inf)
    best.scatter_reduce_(0, owner, d2, reduce="amin")
    order = torch.arange(len(owner), device=graph.device)
    first = owner.new_full((len(graph),), len(owner))
    first.scatter_reduce_(
        0, owner, order.masked_fill(d2 > best[owner], len(owner)), reduce="amin"
    )
    return shifts[first]


def pad_rows(table):
    # Dynamic dimensions of size zero or one specialize a compiled graph.
    if len(table) < 2:
        return torch.nn.functional.pad(table, (0, 0, 0, 2 - len(table)))
    return table


@torch.no_grad()
def multipole_graph(data, cutoff):
    """Build integer support and reciprocal indices for a batch.

    Parameters
    ----------
    data : dict
        Atomic positions, batch indices, cells, periodic flags and directed edges.
    cutoff : float
        Short-range cutoff in angstroms.

    Returns
    -------
    dict of torch.Tensor
        Integer node shifts, node-to-leaf-cluster edges, reciprocal modes and
        leaf-cluster-to-mode edges.
        Edge tables store source, target, optional image shifts and a validity flag.

    Examples
    --------
    >>> data = dict(positions=torch.zeros(1, 3), batch=torch.zeros(1, dtype=torch.long),
    ...             lattice=torch.zeros(1, 3, 3), edge_index=torch.empty(2, 0, dtype=torch.long),
    ...             edge_shifts=torch.empty(0, 3, dtype=torch.long))
    >>> multipole_graph(data, 5.)["fmm_node_shifts"].shape
    torch.Size([1, 3])
    """
    from tace.models.les import reciprocal_pairs

    cells, batch, positions = data["lattice"], data["batch"], data["positions"]
    pbc = data.get("pbc")
    if pbc is None:
        pbc = cells.ne(0).any((1, 2))[:, None].expand(-1, 3)
    if (pbc.any(1) & ~pbc.all(1)).any():
        raise ValueError("NEMORA requires isolated or fully periodic structures.")
    periodic = pbc.all(1)
    node_index = torch.arange(len(batch), device=batch.device)
    node_leaf_cluster_edge_shifts = data["edge_shifts"].long()
    source_node, target_leaf_cluster = data["edge_index"]
    node_leaf_cluster_edge_vector = (
        positions[source_node]
        - positions[target_leaf_cluster]
        - translate(node_leaf_cluster_edge_shifts.to(cells), cells, batch[source_node])
    )
    # Each node anchors one leaf cluster, with its own self-edge.
    node_leaf_cluster_cutoff = cutoff / 2
    within_leaf_cluster = (
        node_leaf_cluster_edge_vector.square().sum(-1) <= node_leaf_cluster_cutoff**2
    )
    node_leaf_cluster_edges = torch.cat(
        (
            source_node[:, None],
            target_leaf_cluster[:, None],
            node_leaf_cluster_edge_shifts,
        ),
        1,
    )[within_leaf_cluster]
    node_leaf_cluster_self_edges = torch.stack((node_index, node_index), 1)
    node_leaf_cluster_edges = torch.cat(
        (
            torch.nn.functional.pad(node_leaf_cluster_self_edges, (0, 3)),
            node_leaf_cluster_edges,
        )
    )
    node_leaf_cluster_edges = torch.nn.functional.pad(
        node_leaf_cluster_edges, (0, 1), value=1
    )

    node_shifts = torch.zeros_like(positions, dtype=torch.long)
    if periodic.any():
        basis = torch.where(
            periodic[:, None, None],
            cells,
            torch.eye(3, device=cells.device, dtype=cells.dtype),
        )
        node_shifts = (
            translate(positions, torch.linalg.inv(basis), batch).round().long()
        )
        modes, mode_batch, leaf_cluster_index, mode_index = reciprocal_pairs(
            cells, batch, periodic, cutoff
        )
        modes = torch.cat((mode_batch[:, None], modes), 1)
        leaf_cluster_mode_edges = torch.stack(
            (leaf_cluster_index, mode_index, torch.ones_like(mode_index)), 1
        )
    else:
        modes = batch.new_empty(0, 4)
        leaf_cluster_mode_edges = batch.new_empty(0, 3)

    return {
        "fmm_node_shifts": node_shifts,
        "fmm_node_leaf_cluster_edges": pad_rows(node_leaf_cluster_edges),
        "fmm_modes": pad_rows(modes),
        "fmm_leaf_cluster_mode_edges": pad_rows(leaf_cluster_mode_edges),
    }
