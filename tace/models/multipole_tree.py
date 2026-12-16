################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""Differentiable geometry on an adaptive multipole graph."""

from typing import NamedTuple

import torch

from tace.dataset.multipole_graph import multipole_graph, reduce_rows, translate


class MultipoleTree(NamedTuple):
    """Breadth-first boxes with parent indices local to the preceding level."""

    positions: torch.Tensor
    centers: torch.Tensor
    sizes: torch.Tensor
    counts: torch.Tensor
    batch: torch.Tensor
    leaves: torch.Tensor
    parents: list[torch.Tensor]
    edges: torch.Tensor
    vectors: torch.Tensor
    envelope: torch.Tensor
    periodic: torch.Tensor
    cells: torch.Tensor


def multipole_tree(positions, batch, cells, pbc, cutoff, topology=None):
    """Build independent covariant hierarchies and periodic image offsets.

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
        Precomputed integer tables from ``multipole_graph``.

    Returns
    -------
    MultipoleTree
        Box geometry, atom assignments and directed transport edges.

    Examples
    --------
    >>> x = torch.tensor([[0., 0., 0.], [16., 0., 0.]])
    >>> tree = multipole_tree(x, torch.zeros(2, dtype=torch.long), x.new_zeros(1, 3, 3), None, 4.)
    >>> tree.edges.shape
    torch.Size([2, 2])
    """
    if topology is None or "fmm_atoms" not in topology:
        topology = multipole_graph(positions, batch, cells, pbc)
    periodic = cells.ne(0).any((1, 2)) if pbc is None else pbc.any(1)
    atoms = topology["fmm_atoms"]
    basis = torch.where(
        periodic[:, None, None],
        cells,
        torch.eye(3, device=cells.device, dtype=cells.dtype),
    )
    # Cofactors keep both the strain derivative and the inverse inside the graph.
    a, b, c = basis.unbind(1)
    cofactor = torch.stack(
        (torch.linalg.cross(b, c), torch.linalg.cross(c, a), torch.linalg.cross(a, b)),
        2,
    )
    volume = (a * cofactor[:, :, 0]).sum(1)
    frac = translate(positions, cofactor / volume[:, None, None], batch)
    wrapped = translate((frac - atoms[:, :3]) * atoms[:, 3:6], cells, batch)
    positions = torch.where(periodic[batch, None], wrapped, positions)
    leaves = atoms[:, 6].contiguous()
    roots = torch.arange(cells.size(0), device=batch.device, dtype=torch.long)
    parents, graphs = [], [roots]
    while f"fmm_level_{len(parents)}" in topology:
        level = topology[f"fmm_level_{len(parents)}"]
        parent, graph = level[:, 0], level[:, 1]
        parents.append(parent.contiguous())
        graphs.append(graph)
    owner = torch.cat(graphs)
    indices = topology["fmm_members"]
    member, group = indices[:, 0], indices[:, 1]
    xyz = positions[member]
    count = reduce_rows(torch.ones_like(group), group, owner.size(0)).clamp_min(1)
    centers = reduce_rows(xyz, group, owner.size(0)) / count[:, None]
    square = (xyz - centers[group]).square().sum(1)
    sizes = (reduce_rows(square, group, owner.size(0)) / count + cutoff**2).sqrt()
    radii = (
        square.new_zeros(owner.size(0))
        .scatter_reduce(0, group, square, reduce="amax")
        .clamp_min(1e-24)
        .sqrt()
    )
    pairs = topology["fmm_pairs"]
    source, target = pairs[:, 0], pairs[:, 1]
    edges = torch.stack((source, target))
    vectors = (
        centers[source]
        - centers[target]
        - translate(pairs[:, 2:].reshape(-1, 3).to(cells), cells, owner[source])
    )
    distance = vectors.square().sum(1).clamp_min(1e-24).sqrt()
    gap = (distance - (radii[source] + radii[target])) / cutoff
    u = gap.clamp(0, 1)
    envelope = u.pow(3) * (10 - 15 * u + 6 * u.square())
    return MultipoleTree(
        positions,
        centers,
        sizes,
        count,
        owner,
        leaves,
        parents,
        edges,
        vectors,
        envelope,
        periodic,
        cells,
    )
