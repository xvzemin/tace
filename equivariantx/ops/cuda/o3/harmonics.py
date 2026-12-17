"""Fused solid harmonics using EQX's differentiable row programs."""

import torch

from ....utils.harmonics import harmonic_row_program
from ...common.edge import edge_program


@torch.compiler.assume_constant_result
def component_program(lmax):
    return harmonic_row_program(lmax, "component")


def solid_polynomials(lmax, xyz):
    vectors = xyz.reshape(-1, 3)
    rows = torch.arange(vectors.size(0), device=xyz.device)
    values = edge_program(
        "cuda", component_program(lmax), 0, rows, rows, vectors, inline=False
    )[0]
    return values.reshape(*xyz.shape[:-1], (lmax + 1) ** 2)
