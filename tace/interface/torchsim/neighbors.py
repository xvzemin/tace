################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import math

import torch


class VerletNeighbors:
    """Cache candidate image pairs for complete batched cutoff searches.

    Parameters
    ----------
    search : callable
        TorchSim neighbor-list function returning all directed image pairs.
    skin : float
        Extra search radius in angstroms. Returned edges use the physical cutoff.
    """

    def __init__(self, search, skin):
        if not math.isfinite(skin) or skin <= 0:
            raise ValueError("neighbor_skin must be finite and positive.")
        self.search, self.skin = search, float(skin)
        self.reference = None

    @staticmethod
    def offsets(cell, shifts, systems):
        if len(cell) == 1:
            return shifts.to(cell.dtype) @ cell[0]
        return torch.bmm(shifts.to(cell.dtype).unsqueeze(1), cell[systems]).squeeze(1)

    def select(self, positions, cell, pbc, cutoff, systems, offsets):
        edges, membership, shifts = self.candidates
        lengths = (positions[edges[1]] - positions[edges[0]] + offsets).norm(dim=1)
        gap = (lengths - cutoff).abs().amin().item() if len(lengths) else self.skin
        if self.roundoff >= self.skin or gap <= self.roundoff:
            # A narrow search owns the backend's equality convention at the cutoff.
            return self.search(positions, cell, pbc, cutoff, systems), 0.0
        inside = (lengths < cutoff).nonzero().flatten()
        return (
            edges.index_select(1, inside),
            membership.index_select(0, inside),
            shifts.index_select(0, inside),
        ), min(self.skin, gap) - self.roundoff

    @torch.no_grad()
    def __call__(self, positions, cell, pbc, cutoff, systems):
        same = (
            self.reference is not None
            and self.reference.shape == positions.shape
            and self.cell.shape == cell.shape
            and self.cutoff == cutoff
            and torch.equal(self.pbc, pbc)
            and torch.equal(self.systems, systems)
        )
        if same and positions.numel():
            fixed = torch.equal(cell, self.cell)
            if fixed or self.inverse is not None:
                delta = positions - self.reference
                if fixed:
                    strain_bound = 0.0
                else:
                    strain = self.inverse @ (cell - self.cell)
                    delta -= self.offsets(strain, self.reference, systems)
                    strain_bound = (cutoff + self.skin) * torch.linalg.matrix_norm(
                        strain
                    ).amax()
                # Every image vector changes by at most 2u + R ||strain|| at radius R.
                bound = (2 * delta.norm(dim=1).amax() + strain_bound).item()
                if bound < self.gap:
                    return self.active
                if bound < self.skin - self.roundoff:
                    offsets = (
                        self.image_offsets
                        if fixed
                        else self.offsets(cell, self.candidates[2], self.candidates[1])
                    )
                    return self.select(positions, cell, pbc, cutoff, systems, offsets)[
                        0
                    ]

        self.candidates = self.search(positions, cell, pbc, cutoff + self.skin, systems)
        edges, membership, shifts = self.candidates
        self.candidates = edges, membership, shifts.long()
        self.image_offsets = self.offsets(cell, shifts, membership)
        self.reference, self.cell = positions.clone(), cell.clone()
        self.pbc, self.systems, self.cutoff = pbc.clone(), systems.clone(), cutoff
        self.inverse = None
        if bool(pbc.all()):
            inv, info = torch.linalg.inv_ex(cell)
            if bool(
                (
                    (info == 0) & (cell.norm(dim=(1, 2)) * inv.norm(dim=(1, 2)) < 1e6)
                ).all()
            ):
                self.inverse = inv
        scale = positions.abs().amax().item() if positions.numel() else 0.0
        if self.image_offsets.numel():
            scale += self.image_offsets.abs().amax().item()
        self.roundoff = max(
            128 * torch.finfo(positions.dtype).eps * (1 + scale + cutoff),
            8 * torch.finfo(torch.float32).eps * (1 + cutoff),
        )
        self.active, self.gap = self.select(
            positions, cell, pbc, cutoff, systems, self.image_offsets
        )
        return self.active
