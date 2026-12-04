################################################################################
# Authors: Ilyes Batatia
# License: MIT, see LICENSE.md
################################################################################

"""Generalized Clebsch–Gordan coefficients for MACE contractions."""

from collections import defaultdict

import torch
from e3nn import o3

MACE_FOURTH_ORDER_IRREPS = frozenset(o3.Irrep(l, (-1) ** l) for l in range(12))


def _coupling_paths(irreps, degree, allowed, outputs=None):
    if degree == 1:
        return [
            (ir, (start,), torch.eye(ir.dim, dtype=torch.float64, device="cpu"))
            for (_, ir), sl in zip(irreps, irreps.slices())
            for start in range(sl.start, sl.stop, ir.dim)
        ]

    paths = []
    for left, offsets, block in _coupling_paths(irreps, degree - 1, allowed):
        for (_, right), sl in zip(irreps, irreps.slices()):
            for out in left * right:
                if (outputs is not None and out not in outputs) or (
                    allowed is not None and out not in allowed
                ):
                    continue
                cg = o3.wigner_3j(
                    out.l, left.l, right.l, dtype=torch.float64, device="cpu"
                )
                cg = torch.einsum("jk,ijl->ikl", block.flatten(1), cg * out.dim**0.5)
                cg = cg.reshape(out.dim, *block.shape[1:], right.dim)
                for start in range(sl.start, sl.stop, right.dim):
                    paths.append((out, (*offsets, start), cg))
    return sorted(paths, key=lambda path: path[0])


def mace_couplings(
    irreps_in: o3.Irreps,
    irreps_out: o3.Irreps,
    correlation: int,
    *,
    identical_inputs: bool = False,
) -> tuple[list[tuple[tuple[int, ...], int, int, float]], list[int]]:
    """Build sparse generalized CG coefficients for all MACE orders.

    Parameters
    ----------
    irreps_in, irreps_out : o3.Irreps
        Angular representations with unit multiplicities.
    correlation : int
        Maximum number of input factors.
    identical_inputs : bool, optional
        Combine monomials with identical factors. Weight blocks are ordered
        by output and descending degree for either choice.

    Returns
    -------
    entries : list of tuple
        Input components, path index, output component and coefficient.
    counts : list of int
        Number of paths per weight block.

    Examples
    --------
    >>> scalar = o3.Irreps("0e")
    >>> mace_couplings(scalar, scalar, 2)
    ([((0, 0), 0, 0, 1.0), ((0,), 1, 0, 1.0)], [1, 1])
    """
    groups = {}
    for degree in range(1, correlation + 1):
        paths = _coupling_paths(
            irreps_in,
            degree,
            MACE_FOURTH_ORDER_IRREPS if degree == 4 else None,
            irreps_out,
        )
        for (_, ir), sl in zip(irreps_out, irreps_out.slices()):
            blocks = [(offsets, cg) for out, offsets, cg in paths if out == ir]
            if blocks:
                groups[sl.start, -degree] = blocks

    entries, counts = [], []
    path = 0
    for start, order in sorted(groups):
        blocks = groups[start, order]
        counts.append(len(blocks))
        for offsets, cg in blocks:
            indices = cg.nonzero(as_tuple=True)
            terms = defaultdict(float)
            for m, *axes, value in zip(
                *(i.tolist() for i in indices), cg[indices].tolist()
            ):
                key = tuple(i + j for i, j in zip(axes, offsets))
                if identical_inputs:
                    key = tuple(sorted(key))
                terms[m, key] += value
            for (m, key), value in terms.items():
                if value:
                    entries.append((key, path, start + m, value))
            path += 1
    return entries, counts
