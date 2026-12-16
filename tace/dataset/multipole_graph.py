################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""Adaptive atom-to-box and box-to-box graphs for multipole transport."""

import torch

LEAF_CAPACITY = 16
SEPARATION = 0.5
FMM_INPUTS = ("fmm_atoms", "fmm_members", "fmm_pairs")
EXPORT_DEPTH = 3


class MultipoleCollater:
    """Attach integer multipole tables to a collated training batch."""

    def __init__(self, collate):
        self.collate = collate

    def __call__(self, samples):
        batch = self.collate(samples)
        batch.update(
            multipole_graph(batch.positions, batch.batch, batch.lattice, batch.pbc)
        )
        return batch


def reduce_rows(values, index, size):
    return values.new_zeros((size, *values.shape[1:])).index_add_(0, index, values)


def translate(images, cells, batch):
    return torch.bmm(images[:, None], cells[batch]).squeeze(1)


@torch.no_grad()
def split_boxes(offset, group, counts, radius, frames, periodic, root):
    # Use only unambiguous principal axes. At a degenerate eigenvalue,
    # distances to the center still distinguish concentric shells.
    active = counts > (1 if root else LEAF_CAPACITY)
    atoms = active[group].nonzero().flatten()
    if not atoms.numel():
        return atoms, atoms, atoms
    boxes, index = torch.unique(group[atoms], return_inverse=True)
    r = offset[atoms]
    axes = frames[boxes]
    if not periodic[boxes].all():
        cov = reduce_rows(r[:, :, None] * r[:, None, :], index, len(boxes))
        eig, principal = torch.linalg.eigh(cov)
        scale = eig[:, -1:].clamp_min(1e-20)
        gaps = eig.diff(dim=1) > scale * 1e-7
        distinct = torch.stack((gaps[:, 0], gaps.all(1), gaps[:, 1]), dim=1)
        principal = principal * ((eig > scale * 1e-4) & distinct)[:, None]
        axes = torch.where(periodic[boxes, None, None], axes, principal)
    projected = torch.bmm(r[:, None], axes[index]).squeeze(1)
    tol = 1e-9 * radius[boxes][index, None]
    # Keep points on a splitting plane together, independent of eigenvector sign.
    side = (projected > tol).long() - (projected < -tol).long()
    key = 13 + side[:, 0] + 3 * side[:, 1] + 9 * side[:, 2]
    key = torch.where(
        key == 13,
        key + 14 * (r.square().sum(1) > 0.5 * radius[boxes][index].square()),
        key,
    )
    labels, child = torch.unique(28 * index + key, return_inverse=True)
    parent = labels // 28
    # Identical or symmetry-tied points with no covariant split remain a leaf.
    split = torch.bincount(parent, minlength=len(boxes)) > 1
    keep = split[parent]
    selected = split[index]
    return (
        atoms[selected],
        (keep.long().cumsum(0) - 1)[child[selected]],
        boxes[parent[keep]],
    )


@torch.no_grad()
def image_offsets(cells, inverse):
    # For the closest fractional displacement x, neither x+e_i nor x-e_i
    # can be shorter. Thus |x G| <= diag(G)/2 for G = H H^T.
    gram = cells @ cells.mT
    skew = gram - torch.diag_embed(gram.diagonal(dim1=1, dim2=2))
    active = (skew.abs() > 1e-10).any((1, 2)) & inverse.ne(0).any((1, 2))
    if not active.any():
        return None
    diagonal = gram.diagonal(dim1=1, dim2=2)
    limit = (diagonal[:, :, None] * (inverse.mT @ inverse).abs()).sum(1)
    bound = (0.5 * (1 + limit[active])).amax(0).long().tolist()
    axes = [torch.arange(-k, k + 1, device=cells.device) for k in bound]
    shifts = torch.cartesian_prod(*axes).to(cells)
    return shifts, shifts @ cells, active


def interaction_list(centers, radii, batch, parents, cells, inverse):
    """Visit unresolved box pairs recursively, never forming a dense distance matrix."""
    roots = torch.arange(len(cells), device=batch.device)
    source = target = roots
    children = torch.cat([roots[:0], *parents])
    counts = torch.bincount(children, minlength=len(centers))
    starts = counts.cumsum(0) - counts + len(roots)
    offsets = image_offsets(cells, inverse) if parents else None
    accepted = []
    for _ in range(len(parents) + 1):
        graph = batch[source]
        delta = centers[source] - centers[target]
        images = translate(delta.detach(), inverse, graph).round()
        if offsets is not None:
            with torch.no_grad():
                shifts, translations, active = offsets
                rows = active[graph].nonzero().flatten()
                index = graph[rows]
                remainder = delta[rows] - translate(images[rows], cells, index)
                distances = (remainder[:, None] - translations[index]).square().sum(2)
                images[rows] += shifts[distances.argmin(1)]
        delta = delta - translate(images, cells, graph)
        distance = delta.square().sum(1).clamp_min(1e-24).sqrt()
        extent = radii[source] + radii[target]
        far = extent < SEPARATION * distance.detach()
        terminal = (counts[source] == 0) & (counts[target] == 0)
        emit = (far | terminal) & (source != target)
        accepted.append(
            torch.cat((source[emit, None], target[emit, None], images[emit].long()), 1)
        )
        pending = ~(far | terminal)
        a, b = source[pending], target[pending]
        if not a.numel():
            break
        # A terminal box paired with a nonterminal one keeps its own index.
        na, nb = counts[a].clamp_min(1), counts[b].clamp_min(1)
        ends = (na * nb).cumsum(0)
        row = torch.repeat_interleave(na * nb)
        sub = torch.arange(len(row), device=batch.device) - (ends - na * nb)[row]
        source = torch.where(counts[a] > 0, starts[a], a)[row] + sub // nb[row]
        target = torch.where(counts[b] > 0, starts[b], b)[row] + sub % nb[row]
    return torch.cat(accepted)


@torch.no_grad()
def multipole_graph(positions, batch, cells, pbc, depth=None):
    """Build integer box assignments, image shifts and directed interaction lists.

    Parameters
    ----------
    positions : torch.Tensor
        Positions in angstroms, shape (N, 3).
    batch : torch.Tensor
        Structure indices, shape (N,).
    cells : torch.Tensor
        Row lattice vectors in angstroms, shape (B, 3, 3).
    pbc : torch.Tensor or None
        Periodic axes, shape (B, 3).
    depth : int, optional
        Number of transitions in a compiled graph. Pad shallower trees.

    Returns
    -------
    dict of torch.Tensor
        Atom, membership, edge and per-level index tables.

    Examples
    --------
    >>> x = torch.tensor([[0., 0., 0.], [16., 0., 0.]])
    >>> tree = multipole_graph(x, torch.zeros(2, dtype=torch.long), x.new_zeros(1, 3, 3), None)
    >>> tree["fmm_pairs"].shape
    torch.Size([2, 5])
    """
    n = len(cells)
    if pbc is None:
        pbc = cells.detach().ne(0).any((1, 2))[:, None].expand(-1, 3)
    if (pbc.any(1) & ~pbc.all(1)).any():
        raise ValueError("NEMORA requires isolated or fully periodic structures.")
    periodic = pbc.any(1)
    basis = torch.where(
        periodic[:, None, None],
        cells,
        torch.eye(3, device=cells.device, dtype=cells.dtype),
    )
    inverse = torch.linalg.inv(basis)
    frames = torch.linalg.qr(basis.detach().mT).Q
    frac = translate(positions, inverse, batch)
    phase = frac * (2 * torch.pi)
    sin = reduce_rows(phase.sin(), batch, n)
    cos = reduce_rows(phase.cos(), batch, n)
    center = torch.atan2(sin, cos) / (2 * torch.pi)
    count = torch.bincount(batch, minlength=n)[:, None]
    # A uniform periodic orbit has no preferred origin. Pool that axis
    # at the common center instead of choosing an arbitrary lattice cut.
    resolved = sin.square() + cos.square() > (count * 1e-6).square()
    images = (frac - center[batch] + 0.5 + 1e-10).floor()
    wrapped = translate((frac - images) * resolved[batch], cells, batch)
    positions = torch.where(periodic[batch, None], wrapped, positions)

    atoms = torch.arange(len(batch), device=batch.device)
    groups = batch
    graph = torch.arange(n, device=batch.device)
    leaves = torch.empty_like(batch)
    parents, centers, members, radii, graphs = [], [], [], [], []
    start = 0
    while True:
        count = torch.bincount(groups, minlength=len(graph))
        xyz = positions[atoms]
        mean = reduce_rows(xyz, groups, len(graph)) / count[:, None].clamp_min(1)
        offset = xyz - mean[groups]
        square = offset.square().sum(1)
        radius = (
            square.new_zeros(len(graph))
            .scatter_reduce(0, groups, square, reduce="amax")
            .clamp_min(1e-24)
            .sqrt()
        )
        centers.append(mean)
        members.append(torch.stack((atoms, groups + start), 1))
        radii.append(radius)
        graphs.append(graph)
        leaves[atoms] = groups + start
        selected, groups, parent = split_boxes(
            offset,
            groups,
            count,
            radius,
            frames[graph],
            periodic[graph],
            root=not parents,
        )
        if not selected.numel():
            break
        parents.append(parent + start)
        start += len(graph)
        atoms = atoms[selected]
        graph = graph[parent]

    centers = torch.cat(centers)
    graphs = torch.cat(graphs)
    pairs = interaction_list(
        centers, torch.cat(radii), graphs, parents, cells, inverse * pbc[:, None]
    )
    data = {
        "fmm_atoms": torch.cat(
            (images.long(), resolved[batch].long(), leaves[:, None]), 1
        ),
        "fmm_members": torch.cat(members),
        "fmm_pairs": pairs,
    }
    start = 0
    for i, parent in enumerate(parents):
        data[f"fmm_level_{i}"] = torch.stack((parent - start, graphs[parent]), 1)
        start += n if i == 0 else len(parents[i - 1])
    if depth is not None:
        pad_levels(data, depth)
    return data


def topology_keys(depth):
    return FMM_INPUTS + tuple(f"fmm_level_{i}" for i in range(depth))


def pad_levels(data, depth):
    if f"fmm_level_{depth}" in data:
        raise ValueError(
            f"FMM tree exceeds the exported depth {depth}. Export with a deeper example."
        )
    pairs = data["fmm_pairs"]
    if not len(pairs):
        data["fmm_pairs"] = pairs.new_zeros(2, 5)
    for i in range(depth):
        key = f"fmm_level_{i}"
        if key not in data:
            data[key] = pairs.new_zeros(2, 2)
