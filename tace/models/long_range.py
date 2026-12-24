################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import math

import numpy as np
import torch

__all__ = ["reciprocal_pairs", "isolated_pairs", "gaussian_radial"]


def reciprocal_pairs(cell, batch, periodic, dl):
    """Select each cell's half-sphere of reciprocal modes and its atom pairs."""
    cells = cell.detach().cpu().numpy()
    groups = batch.detach().cpu().numpy()
    owners = np.flatnonzero(periodic.detach().cpu().numpy())
    bounds = np.floor(np.linalg.norm(cells[owners], axis=-1) / dl + 1e-12).astype(
        np.int64
    )
    sides = 2 * bounds + 1
    ends = sides.prod(-1).cumsum()
    starts = ends - sides.prod(-1)
    inverse = np.linalg.inv(cells[owners])
    modes, graphs = [], []
    # Bound candidate storage without a loop over individual crystals.
    for start in range(0, int(ends[-1]) if len(ends) else 0, 131072):
        flat = np.arange(start, min(start + 131072, int(ends[-1])))
        graph = np.searchsorted(ends, flat, side="right")
        local, side = flat - starts[graph], sides[graph]
        integers = np.stack(
            (
                local // (side[:, 1] * side[:, 2]),
                local // side[:, 2] % side[:, 1],
                local % side[:, 2],
            ),
            -1,
        )
        integers -= bounds[graph]
        x, y, z = integers.T
        keep = (x > 0) | ((x == 0) & (y > 0)) | ((x == 0) & (y == 0) & (z > 0))
        integers, graph = integers[keep], graph[keep]
        k = 2 * math.pi * np.einsum("ni,nji->nj", integers, inverse[graph])
        keep = np.square(k).sum(-1) <= (2 * math.pi / dl) ** 2 * (1 + 8e-15)
        modes.append(integers[keep])
        graphs.append(owners[graph[keep]])
    modes = np.concatenate(modes) if modes else np.empty((0, 3), dtype=np.int64)
    graphs = np.concatenate(graphs) if graphs else np.empty(0, dtype=np.int64)
    counts = np.bincount(groups, minlength=len(cells))
    sizes = counts[graphs]
    index = np.repeat(np.arange(len(graphs)), sizes)
    offsets = np.cumsum(sizes) - sizes
    atom_starts = np.cumsum(counts) - counts
    order = np.argsort(groups, kind="stable")
    atoms = order[atom_starts[graphs[index]] + np.arange(len(index)) - offsets[index]]
    return tuple(
        torch.as_tensor(v, device=cell.device, dtype=torch.long)
        for v in (modes, graphs, atoms, index)
    )


def isolated_pairs(batch, periodic):
    """Return unordered pairs within each nonperiodic structure."""
    groups = batch.detach().cpu().numpy()
    owners = np.flatnonzero(~periodic.detach().cpu().numpy())
    counts = np.bincount(groups, minlength=len(periodic))
    sizes = counts[owners] ** 2
    ends = sizes.cumsum()
    flat = np.arange(int(ends[-1]) if len(ends) else 0)
    graph = np.searchsorted(ends, flat, side="right")
    local = flat - (ends - sizes)[graph]
    n = counts[owners[graph]]
    first, second = local // n, local % n
    keep = first < second
    starts = (counts.cumsum() - counts)[owners[graph[keep]]]
    order = np.argsort(groups, kind="stable")
    return tuple(
        torch.as_tensor(order[v[keep] + starts], device=batch.device)
        for v in (first, second)
    )


def gaussian_radial(r2, sigma, max_order=4):
    """Return ``(r^-1 d/dr)^m erf(r/(sqrt(2)*sigma))/r`` through max_order."""
    t = r2 / (2 * sigma**2)
    small = t < 2
    safe_r2 = torch.where(small, 4 * sigma**2, r2)
    radius = safe_r2.sqrt()
    factor = math.sqrt(2 / math.pi) / sigma
    exponential = factor * torch.exp(-safe_r2 / (2 * sigma**2))
    exact = torch.erf(radius / (math.sqrt(2) * sigma)) / radius
    # A convergent power series removes cancellation and the removable r=0
    # singularity, including derivatives needed for force/Hessian training.
    series_t = torch.where(small, t, 0.0)
    values = []
    for m in range(max_order + 1):
        if m:
            exact = (
                -(2 * m - 1) * exact
                + (-1) ** (m - 1) * exponential / sigma ** (2 * m - 2)
            ) / safe_r2
        series = torch.zeros_like(t)
        for n in reversed(range(26)):
            series = series * series_t + (-1) ** n / (
                math.factorial(n) * (2 * n + 2 * m + 1)
            )
        series = series * ((-1) ** m * factor / sigma ** (2 * m))
        values.append(torch.where(small, series, exact))
    return values
