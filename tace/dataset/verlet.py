################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import math

import numpy as np
import torch
from ase.geometry import complete_cell

from .neighbors import get_neighborhood, neighbor_rows


class VerletNeighborList:
    """Reuse candidate image pairs for successive geometries.

    Parameters
    ----------
    skin : float
        Extra search radius in angstroms. The returned edges use the physical
        cutoff, not the search radius.
    """

    def __init__(self, skin: float):
        if not np.isfinite(skin) or skin <= 0:
            raise ValueError("Neighbor skin must be finite and positive.")
        self.skin = float(skin)
        self.reference = None

    def __call__(self, *, positions, cutoff, pbc, lattice, backend):
        positions = np.asarray(positions, dtype=np.float64)
        if np.any(np.asarray(pbc) & ~np.any(lattice, axis=1)):
            # Search backends complete missing axes. Their image offsets cannot
            # be reconstructed from a missing physical periodic vector.
            return get_neighborhood(positions, cutoff, pbc, lattice, backend)
        position_scale = max(positions.max(initial=0), -positions.min(initial=0))
        roundoff = 128 * np.finfo(float).eps
        settings = (cutoff, self.skin, tuple(pbc), backend)
        rebuild = (
            self.reference is None
            or self.settings != settings
            or self.reference.shape != positions.shape
        )
        if not rebuild:
            displacement = positions - self.reference
            span = self.max_shift @ np.abs(lattice)
            margin = self.skin - roundoff * (
                position_scale + span.max() + cutoff + self.skin
            )
            if not np.array_equal(self.cell, lattice):
                if not all(pbc) or self.inverse_cell is None:
                    rebuild = True
                else:
                    # v_new = v_ref @ (I + strain) + delta_j - delta_i for
                    # every lattice image, including those outside the list.
                    strain = self.inverse_cell @ (lattice - self.cell)
                    margin -= (cutoff + self.skin) * np.linalg.norm(strain)
                    displacement -= self.reference @ strain
            if not rebuild:
                rebuild = margin <= 0 or np.any(
                    np.einsum("ij,ij->i", displacement, displacement)
                    >= (0.5 * margin) ** 2
                )
        if rebuild:
            edges, shifts, _, cell = get_neighborhood(
                positions, cutoff + self.skin, pbc, lattice, backend
            )
            self.edges, self.shifts = edges, shifts
            self.max_shift = np.abs(shifts).max(axis=0, initial=0)
            self.offsets = shifts @ cell
            self.reference, self.settings, self.cell = positions.copy(), settings, cell
            self.inverse_cell = (
                np.linalg.inv(cell) if all(pbc) and np.linalg.cond(cell) < 1e6 else None
            )

        source, target = self.edges
        vectors = positions[target] - positions[source]
        vectors += (
            self.offsets
            if np.array_equal(self.cell, lattice)
            else self.shifts @ lattice
        )
        squared = np.einsum("ij,ij->i", vectors, vectors)
        cutoff2 = cutoff * cutoff
        # Exact-shell inclusion and floating-point tie handling belong to the backend.
        error = roundoff * (
            position_scale + (self.max_shift @ np.abs(lattice)).max() + cutoff
        )
        if error >= self.skin or np.any(
            np.abs(squared - cutoff2) <= error * (2 * cutoff + error)
        ):
            return get_neighborhood(positions, cutoff, pbc, lattice, backend)
        inside = squared < cutoff2
        return self.edges[:, inside], self.shifts[inside], tuple(pbc), lattice


class TensorVerletList:
    """Cache candidate image pairs for complete batched cutoff searches.

    Parameters
    ----------
    search : callable
        Neighbor-list function returning all directed image pairs.
    skin : float
        Extra search radius in angstroms. Returned edges use the physical cutoff.
    """

    def __init__(self, search, skin):
        if not math.isfinite(skin) or skin <= 0:
            raise ValueError("neighbor_skin must be finite and positive.")
        self.search, self.skin = search, float(skin)
        self.reference = None

    @property
    def nbytes(self):
        if self.reference is None:
            return 0
        return sum(
            t.nbytes
            for t in (
                *self.candidates,
                *self.active,
                self.image_offsets,
                self.reference,
            )
        )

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
            and positions.numel() > 0
            and self.reference.device == positions.device
            and self.reference.dtype == positions.dtype
            and self.cell.dtype == cell.dtype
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


class DeviceNeighborList:
    """Build a single ASE graph without round-tripping the edges through NumPy."""

    def __init__(self, device, skin):
        self.device = device
        self.verlet = TensorVerletList(self.search, skin) if skin else None

    def search(self, positions, cell, pbc, cutoff, systems):
        n = len(positions)
        flags, lattice = self.geometry
        center, neighbor, shifts = neighbor_rows(
            positions, np.array([0, n]), cutoff, flags, lattice, self.device
        )
        if not flags.all():
            shifts = shifts * pbc[0]
        if ((neighbor < 0) | (neighbor >= n)).any():
            raise RuntimeError(
                "NVIDIA ALCHEMI Toolkit-Ops returned an invalid atom index"
            )
        edges = torch.stack((center, neighbor)).long()
        shifts = shifts.long()
        # Keep periodic images of the center, but never its zero-offset copy.
        if (center == neighbor).any():
            keep = (center != neighbor) | shifts.any(dim=1)
            edges, shifts = edges[:, keep], shifts[keep]
        return edges, center.new_zeros(edges.size(1), dtype=torch.long), shifts

    @torch.no_grad()
    def __call__(self, *, positions, cutoff, pbc, lattice, backend):
        if not len(positions) or np.any(np.asarray(pbc) & ~np.any(lattice, axis=1)):
            return get_neighborhood(positions, cutoff, pbc, lattice, backend)
        self.geometry = np.array([pbc]), complete_cell(lattice)[None]
        pos = torch.as_tensor(positions, device=self.device, dtype=torch.float64)
        flags = torch.as_tensor(self.geometry[0], device=self.device)
        if self.verlet is None:
            edges, _, shifts = self.search(pos, None, flags, cutoff, None)
        else:
            cell = torch.as_tensor(
                np.asarray(lattice)[None], device=self.device, dtype=pos.dtype
            )
            systems = torch.zeros(len(pos), dtype=torch.long, device=self.device)
            edges, _, shifts = self.verlet(pos, cell, flags, cutoff, systems)
        return edges, shifts, tuple(pbc), lattice
