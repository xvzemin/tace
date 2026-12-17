"""Real component-normalized solid harmonics in the y-polar basis."""

import math

import torch


def solid_polynomials(lmax: int, xyz: torch.Tensor) -> torch.Tensor:
    """Evaluate the homogeneous Legendre recurrence without angles or division by r."""
    x, y, z = xyz.unbind(-1)
    one = torch.ones_like(y)
    if lmax == 0:
        return one.unsqueeze(-1)
    first = math.sqrt(3.0)
    lower = [one]
    prev = [first * x, first * y, first * z]
    values = lower + prev
    if lmax > 1:
        r2 = x * x + y * y + z * z
        for l in range(2, lmax + 1):
            # The sectoral pair is proportional to Im/Re (z + i x)**l.
            scale = math.sqrt((2 * l + 1) / (2 * l))
            row = [scale * (z * prev[0] + x * prev[-1])]
            for m in range(1 - l, l):
                den = l * l - m * m
                a = math.sqrt((4 * l * l - 1) / den)
                term = a * y * prev[l - 1 + m]
                if abs(m) < l - 1:
                    b = math.sqrt(
                        (2 * l + 1) * ((l - 1) ** 2 - m * m) / ((2 * l - 3) * den)
                    )
                    term = term - b * r2 * lower[l - 2 + m]
                row.append(term)
            row.append(scale * (z * prev[-1] - x * prev[0]))
            values.extend(row)
            lower, prev = prev, row
    return torch.stack(values, -1)
