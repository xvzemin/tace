################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""Differentiable geometry for regularized multipole transport."""

from typing import NamedTuple

import torch

from tace.dataset.multipole_graph import multipole_graph, reduce_rows, translate


class MultipoleTree(NamedTuple):
    """Directed edges between nodes, leaf clusters, root clusters and reciprocal modes.

    Each ``source_target_edge_index`` has shape ``(2, E)`` with sources in row 0
    and targets in row 1. Edge vectors point from the target to the source.
    """

    node_batch: torch.Tensor
    graph_periodic: torch.Tensor
    num_nodes_per_graph: torch.Tensor
    leaf_cluster_root_cluster_edge_index: torch.Tensor
    leaf_cluster_root_cluster_edge_vector: torch.Tensor
    root_cluster_radius: torch.Tensor
    node_leaf_cluster_edge_index: torch.Tensor
    node_leaf_cluster_edge_vector: torch.Tensor
    node_leaf_cluster_edge_weight: torch.Tensor
    leaf_cluster_radius: torch.Tensor
    leaf_cluster_leaf_cluster_edge_index: torch.Tensor
    leaf_cluster_leaf_cluster_edge_vector: torch.Tensor
    leaf_cluster_leaf_cluster_edge_cutoff: torch.Tensor
    leaf_cluster_mode_edge_index: torch.Tensor
    leaf_cluster_mode_edge_phase: torch.Tensor
    mode_square: torch.Tensor
    mode_cutoff: torch.Tensor
    graph_volume: torch.Tensor


def standalone_graph(positions, batch, cells, pbc, cutoff):
    from tace.dataset.neighbour_list import get_neighborhood_batch

    num_nodes_per_graph = torch.bincount(batch, minlength=len(cells))
    ptr = torch.nn.functional.pad(num_nodes_per_graph.cumsum(0), (1, 0))
    order = batch.argsort(stable=True)
    edge_index, edge_shifts, _ = get_neighborhood_batch(
        positions[order].detach(), ptr, cutoff, pbc, cells.detach(), backend="ase"
    )
    return dict(
        positions=positions,
        batch=batch,
        lattice=cells,
        pbc=pbc,
        edge_index=order[torch.as_tensor(edge_index, device=batch.device)],
        edge_shifts=torch.as_tensor(edge_shifts, device=batch.device),
    )


def reciprocal_geometry(positions, cells, batch, periodic, cutoff, topology):
    basis = torch.where(
        periodic[:, None, None],
        cells,
        torch.eye(3, device=cells.device, dtype=cells.dtype),
    )
    # Cofactors keep strain derivatives in the joint training graph.
    a, b, c = basis.unbind(1)
    dual = torch.stack(
        (torch.linalg.cross(b, c), torch.linalg.cross(c, a), torch.linalg.cross(a, b)),
        1,
    )
    det = (a * dual[:, 0]).sum(1)
    dual = dual / det[:, None, None]
    modes = topology["fmm_modes"]
    mode_batch = modes[:, 0]
    frequency = translate(modes[:, 1:].to(cells), dual, mode_batch)
    k2 = frequency.square().sum(1) * cutoff**2
    mode_cutoff = (1 - k2).clamp_min(0).pow(4)
    leaf_cluster_mode_edges = topology["fmm_leaf_cluster_mode_edges"]
    leaf_cluster_index, mode_index, edge_valid = leaf_cluster_mode_edges.unbind(1)
    wrapped_leaf_cluster_positions = positions - translate(
        topology["fmm_node_shifts"].to(cells), cells, batch
    )
    angle = (
        wrapped_leaf_cluster_positions[leaf_cluster_index] * frequency[mode_index]
    ).sum(1) * (2 * torch.pi)
    leaf_cluster_mode_edge_phase = (
        torch.stack((angle.cos(), angle.sin()), dim=1) * edge_valid[:, None]
    )
    return (
        leaf_cluster_mode_edges[:, :2].T,
        leaf_cluster_mode_edge_phase,
        k2,
        mode_cutoff,
        det.abs(),
    )


def multipole_tree(positions, batch, cells, pbc, cutoff, topology=None):
    """Construct smooth supports and long-range transport geometry.

    Parameters
    ----------
    positions : torch.Tensor
        Atomic positions in angstroms, shape (N, 3).
    batch : torch.Tensor
        Structure indices, shape (N,).
    cells : torch.Tensor
        Row lattice vectors in angstroms, shape (B, 3, 3).
    pbc : torch.Tensor or None
        Periodic axes, shape (B, 3). A nonzero cell implies periodicity if omitted.
    cutoff : float
        Short-range cutoff in angstroms.
    topology : dict, optional
        Directed edges and integer tables from the data loader.

    Returns
    -------
    MultipoleTree
        Differentiable supports, directed transfers and periodic structure factors.

    Examples
    --------
    >>> x = torch.tensor([[0., 0., 0.], [16., 0., 0.]])
    >>> tree = multipole_tree(x, torch.zeros(2, dtype=torch.long), x.new_zeros(1, 3, 3), None, 4.)
    >>> tree.node_leaf_cluster_edge_index.shape
    torch.Size([2, 2])
    """
    if pbc is None:
        pbc = cells.ne(0).any((1, 2))[:, None].expand(-1, 3)
    if topology is None:
        topology = standalone_graph(positions, batch, cells, pbc, cutoff)
    if "fmm_node_shifts" not in topology:
        topology = dict(topology, **multipole_graph(topology, cutoff))
    periodic = pbc.all(1)
    num_nodes, num_graphs = positions.size(0), cells.size(0)
    leaf_cluster_index = torch.arange(num_nodes, device=batch.device)
    root_cluster_index = batch
    leaf_cluster_root_cluster_edge_index = torch.stack(
        (leaf_cluster_index, root_cluster_index)
    )
    num_nodes_per_graph = reduce_rows(
        torch.ones_like(batch), batch, num_graphs
    ).clamp_min(1)
    # Only isolated structures use a centroid for the root cluster.
    isolated_leaf_cluster_positions = positions * (~periodic[root_cluster_index, None])
    isolated_root_cluster_positions = (
        reduce_rows(isolated_leaf_cluster_positions, root_cluster_index, num_graphs)
        / num_nodes_per_graph[:, None]
    )
    leaf_cluster_root_cluster_edge_vector = (
        isolated_leaf_cluster_positions
        - isolated_root_cluster_positions[root_cluster_index]
    )
    leaf_cluster_root_cluster_distance_sq = (
        leaf_cluster_root_cluster_edge_vector.square().sum(1)
    )
    root_cluster_radius = (
        cutoff**2
        + reduce_rows(
            leaf_cluster_root_cluster_distance_sq, root_cluster_index, num_graphs
        )
        / num_nodes_per_graph
    ).sqrt()

    # Normalize over all incident clusters for each node.
    node_leaf_cluster_edges = topology["fmm_node_leaf_cluster_edges"]
    node_index, leaf_cluster_index = (
        node_leaf_cluster_edges[:, 0],
        node_leaf_cluster_edges[:, 1],
    )
    node_leaf_cluster_edge_vector = (
        positions[node_index]
        - positions[leaf_cluster_index]
        - translate(node_leaf_cluster_edges[:, 2:5].to(cells), cells, batch[node_index])
    )
    node_leaf_cluster_distance_sq = node_leaf_cluster_edge_vector.square().sum(1)
    node_leaf_cluster_cutoff = cutoff / 2
    node_leaf_cluster_edge_cutoff = (
        1 - node_leaf_cluster_distance_sq * (1 / node_leaf_cluster_cutoff**2)
    ).clamp_min(0).pow(4) * node_leaf_cluster_edges[:, 5]
    node_leaf_cluster_edge_weight = (
        node_leaf_cluster_edge_cutoff
        / reduce_rows(node_leaf_cluster_edge_cutoff, node_index, num_nodes).clamp_min(
            1
        )[node_index]
    )
    leaf_cluster_variance = reduce_rows(
        node_leaf_cluster_edge_cutoff * node_leaf_cluster_distance_sq,
        leaf_cluster_index,
        num_nodes,
    ) / reduce_rows(
        node_leaf_cluster_edge_cutoff, leaf_cluster_index, num_nodes
    ).clamp_min(1)
    leaf_cluster_radius = (cutoff**2 + leaf_cluster_variance).sqrt()

    leaf_cluster_leaf_cluster_edge_index = topology["edge_index"]
    source_leaf_cluster, target_leaf_cluster = leaf_cluster_leaf_cluster_edge_index
    leaf_cluster_leaf_cluster_edge_vector = (
        positions[source_leaf_cluster]
        - positions[target_leaf_cluster]
        - translate(
            topology["edge_shifts"].to(cells), cells, batch[source_leaf_cluster]
        )
    )
    leaf_cluster_leaf_cluster_scaled_distance_sq = (
        leaf_cluster_leaf_cluster_edge_vector.square().sum(1) / cutoff**2
    ).clamp(0, 1)
    leaf_cluster_leaf_cluster_edge_cutoff = (
        4
        * leaf_cluster_leaf_cluster_scaled_distance_sq
        * (1 - leaf_cluster_leaf_cluster_scaled_distance_sq)
    ).pow(4)
    return MultipoleTree(
        batch,
        periodic,
        num_nodes_per_graph,
        leaf_cluster_root_cluster_edge_index,
        leaf_cluster_root_cluster_edge_vector,
        root_cluster_radius[:, None],
        torch.stack((node_index, leaf_cluster_index)),
        node_leaf_cluster_edge_vector,
        node_leaf_cluster_edge_weight,
        leaf_cluster_radius[:, None],
        leaf_cluster_leaf_cluster_edge_index,
        leaf_cluster_leaf_cluster_edge_vector,
        leaf_cluster_leaf_cluster_edge_cutoff,
        *reciprocal_geometry(positions, cells, batch, periodic, cutoff, topology),
    )
