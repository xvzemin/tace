"""Spline interpolation and sampled reconstruction of radial convolution weights."""

import math

import torch
from torch import nn


def hermite_coefficients(values, tangents):
    delta = values[:, 1:] - values[:, :-1]
    left, right = tangents[:, :-1], tangents[:, 1:]
    return torch.stack(
        (values[:, :-1], left, 3 * delta - 2 * left - right, left + right - 2 * delta),
        dim=-2,
    )


class SplineConvWeights(nn.Module):
    """Interpolate frozen radial channels on a uniform Hermite grid.

    Parameters
    ----------
    coefficients : torch.Tensor
        Polynomial coefficients of shape ``(pairs, intervals, 4, channels)``,
        in ascending powers of the fractional interval coordinate.
    cutoff : float
        Right endpoint of the grid in angstroms.

    Examples
    --------
    >>> import torch
    >>> from equivariantx.nn import SplineConvWeights
    >>> f = SplineConvWeights(torch.ones(1, 2, 4, 3), 2.0)
    >>> f(torch.tensor([0.0]), torch.tensor([0])).shape
    torch.Size([1, 3])
    """

    def __init__(self, coefficients, cutoff):
        super().__init__()
        if (
            coefficients.ndim != 4
            or coefficients.shape[2] != 4
            or not all(coefficients.shape)
        ):
            raise ValueError(
                "Expected coefficients of shape (pairs, intervals, 4, channels)."
            )
        if not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("cutoff must be finite and positive.")
        self.register_buffer("coefficients", coefficients.detach())
        self.cutoff = float(cutoff)

    def interval(self, distance):
        r = distance.reshape(-1)
        # Clamp only outside the grid so both endpoints retain their interior slope.
        u = torch.where(r < 0, 0.0, torch.where(r > self.cutoff, 1.0, r / self.cutoff))
        intervals = self.coefficients.shape[1]
        x = u * intervals
        index = x.long().clamp(0, intervals - 1)
        return index, (x - index).to(self.coefficients.dtype).unsqueeze(-1)

    def polynomial(self, pair, index, t):
        a, b, c, d = self.coefficients[pair, index].unbind(1)
        return ((d * t + c) * t + b) * t + a

    def forward(self, distance, pair):
        """Evaluate channels at distances ``(edges,)`` for pair indices ``(edges,)``."""
        index, t = self.interval(distance)
        return self.polynomial(pair, index, t)


class SampleConvWeights(SplineConvWeights):
    """Reconstruct frozen radial channels from selected nonlinear activations.

    Parameters
    ----------
    coefficients : torch.Tensor
        Hermite correction of shape ``(pairs, intervals, 4, channels)``.
    cutoff : float
        Right endpoint of the grid in angstroms.
    indices : torch.Tensor
        Selected channel indices of shape ``(pairs, intervals, samples)``.
    reconstruction : torch.Tensor
        Maps of shape ``(pairs, intervals, samples, channels)``.

    Examples
    --------
    >>> import torch
    >>> from equivariantx.nn import SampleConvWeights
    >>> f = SampleConvWeights(torch.zeros(1, 1, 4, 2), 1.0,
    ...                       torch.zeros(1, 1, 1, dtype=torch.long),
    ...                       torch.ones(1, 1, 1, 2))
    >>> f(torch.tensor([0.5]), torch.tensor([0]), torch.tensor([[2., 3.]]))
    tensor([[2., 2.]])
    """

    def __init__(self, coefficients, cutoff, indices, reconstruction):
        super().__init__(coefficients, cutoff)
        if (
            indices.dtype != torch.long
            or indices.shape[:2] != coefficients.shape[:2]
            or indices.ndim != 3
            or reconstruction.shape != (*indices.shape, coefficients.shape[-1])
        ):
            raise ValueError("Invalid sample indices or reconstruction shape.")
        self.register_buffer("indices", indices)
        self.register_buffer("reconstruction", reconstruction.detach())

    def selected(self, distance, pair):
        index, _ = self.interval(distance)
        return self.indices[pair, index]

    def reconstruct(self, distance, pair, selected):
        index, t = self.interval(distance)
        value = torch.bmm(
            selected.unsqueeze(1), self.reconstruction[pair, index]
        ).squeeze(1)
        return self.polynomial(pair, index, t) + value

    def forward(self, distance, pair, features):
        """Evaluate channels at ``distance`` using live activations ``(edges, channels)``."""
        selected = features.gather(-1, self.selected(distance, pair))
        return self.reconstruct(distance, pair, selected)


def fit_conv_weights(curve, cutoff, intervals, *, device, dtype, num_channels=None):
    """Fit one pair of radial curves per call; evaluate the callable in float64."""
    grid = torch.linspace(
        0.0, cutoff, intervals + 1, device=device, dtype=torch.float64
    )
    with torch.enable_grad():
        values, slopes = torch.autograd.functional.jvp(
            curve, grid, torch.ones_like(grid)
        )
    tangent = slopes * (cutoff / intervals)
    if not torch.isfinite(values).all() or not torch.isfinite(tangent).all():
        raise ValueError("The radial curve or its slope is not finite on the grid.")
    values, tangent = values[None], tangent[None]
    coeff = hermite_coefficients(values, tangent)
    if num_channels is None:
        return (coeff.to(dtype),)
    count = min(num_channels, values.shape[-1])
    # Pivot a local frame in channel space, independently in every interval.
    t = torch.arange(1, count + 2, device=device, dtype=grid.dtype) / (count + 2)
    probes = grid[:-1, None] + t * (cutoff / intervals)
    with torch.no_grad():
        interior = curve(probes.flatten()).reshape(intervals, len(t), -1)
    frame = torch.cat(
        (tangent[0, :-1, None], tangent[0, 1:, None], interior - values[0, :-1, None]),
        dim=1,
    )
    residual = frame.clone()
    picks = []
    available = torch.ones_like(frame[:, 0], dtype=torch.bool)
    for _ in range(count):
        idx = (
            residual.square()
            .sum(1)
            .masked_fill(~available, -1)
            .argmax(-1, keepdim=True)
        )
        available.scatter_(1, idx, False)
        picks.append(idx)
        v = residual.gather(2, idx[:, None].expand(-1, residual.shape[1], -1))
        v = torch.nn.functional.normalize(v, dim=1, eps=1e-24)
        residual = residual - v * (v * residual).sum(1, keepdim=True)
    ids = torch.cat(picks, -1)
    local = frame.gather(2, ids[:, None].expand(-1, frame.shape[1], -1))
    transform = torch.linalg.pinv(local, rtol=1e-9) @ frame
    # Both one-sided values and slopes agree even when adjacent panels select different channels.
    chosen = coeff[0].gather(2, ids[:, None].expand(-1, 4, -1))
    correction = coeff - (chosen @ transform)[None]
    return correction.to(dtype), ids[None], transform[None].to(dtype)
