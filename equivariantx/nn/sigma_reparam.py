"""Spectral reparameterization of matrices and complete irrep channel maps."""

import torch
from torch.nn import functional as F


class SigmaReparam(torch.nn.Module):
    r"""Apply a learned spectral scale to a matrix.

    Parameters
    ----------
    matrix : torch.Tensor
        Initial effective matrix, with shape (..., rows, columns).

    Examples
    --------
    >>> import torch
    >>> matrix = torch.randn(4, 8)
    >>> reparam = SigmaReparam(matrix)
    >>> reparam.gamma.item()
    1.0
    >>> reparam(matrix).shape
    torch.Size([4, 8])

    Notes
    -----
    The gain starts at one. Forward does not update state; call update after
    each optimizer step. Singular vectors are buffers,
    while the spectral estimate retains its derivative with respect to matrix.
    """

    epsilon = 1e-12
    initial_iterations = 32

    def __init__(self, matrix):
        super().__init__()
        dtype = torch.float64 if matrix.dtype == torch.float64 else torch.float32
        self.register_buffer(
            "u",
            F.normalize(
                torch.randn(*matrix.shape[:-1], device=matrix.device, dtype=dtype),
                dim=-1,
            ),
        )
        self.register_buffer(
            "v",
            F.normalize(
                torch.randn(
                    *matrix.shape[:-2],
                    matrix.shape[-1],
                    device=matrix.device,
                    dtype=dtype,
                ),
                dim=-1,
            ),
        )
        self.update(matrix, self.initial_iterations)
        self.gamma = torch.nn.Parameter(
            torch.ones(matrix.shape[:-2], device=matrix.device, dtype=dtype)
        )

    def spectral_norm(self, matrix):
        """Estimate the largest singular value with fixed singular vectors.

        Parameters
        ----------
        matrix : torch.Tensor
            Matrix with shape ``(..., rows, columns)``.

        Returns
        -------
        torch.Tensor
            Spectral estimate with shape ``(...)``, bounded below by epsilon.
        """
        dtype = torch.float64 if matrix.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=matrix.device.type, enabled=False):
            matrix = matrix.to(dtype)
            projected = (matrix @ self.v.to(dtype).unsqueeze(-1)).squeeze(-1)
            return (self.u.to(dtype) * projected).sum(-1).abs().clamp_min(self.epsilon)

    def factor(self, matrix):
        """Return the differentiable multiplicative gain."""
        return (self.gamma / self.spectral_norm(matrix)).to(matrix.dtype)

    def forward(self, matrix):
        """Apply the learned gain divided by the spectral estimate.

        Parameters
        ----------
        matrix : torch.Tensor
            Matrix with shape ``(..., rows, columns)``.

        Returns
        -------
        torch.Tensor
            Reparameterized matrix with the same shape.
        """
        return matrix * self.factor(matrix)[..., None, None]

    @torch.no_grad()
    def update(self, matrix, iterations=1):
        """Advance power iteration without changing the learned gain.

        Parameters
        ----------
        matrix : torch.Tensor
            Current effective matrix with the constructor's shape.
        iterations : int, optional
            Number of power iterations. Defaults to one.
        """
        dtype = torch.float64 if matrix.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=matrix.device.type, enabled=False):
            matrix = matrix.to(dtype)
            u, v = self.u.to(dtype), self.v.to(dtype)
            for _ in range(iterations):
                left = (matrix @ v.unsqueeze(-1)).squeeze(-1)
                length = left.norm(dim=-1, keepdim=True)
                u = torch.where(
                    length > self.epsilon, left / length.clamp_min(self.epsilon), u
                )
                right = (matrix.mT @ u.unsqueeze(-1)).squeeze(-1)
                length = right.norm(dim=-1, keepdim=True)
                v = torch.where(
                    length > self.epsilon, right / length.clamp_min(self.epsilon), v
                )
            self.u.copy_(u)
            self.v.copy_(v)


class IrrepSigmaReparam(torch.nn.Module):
    """Reparameterize complete channel blocks of an equivariant linear map.

    Parameters
    ----------
    linear : equivariantx.o3.Linear or equivalent
        Instructions and irreps of the map. Path normalization is retained.
    weights : sequence of torch.Tensor
        One ``(..., mul_in, mul_out)`` matrix per non-bias instruction.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import o3
    >>> linear = o3.Linear("2x0e + 3x0e", "4x0e", internal_weights=False)
    >>> weights = [torch.randn(ins.path_shape) for ins in linear.instructions]
    >>> reparam = IrrepSigmaReparam(linear, weights)
    >>> len(reparam(weights)) == len(weights)
    True
    """

    def __init__(self, linear, weights):
        super().__init__()
        instructions = tuple(ins for ins in linear.instructions if ins.i_in >= 0)
        self.path_scales = tuple(ins.path_weight for ins in instructions)
        groups = {}
        for index, ins in enumerate(instructions):
            groups.setdefault(linear.irreps_in[ins.i_in].ir, []).append(index)
        plans, path_groups = [], [0] * len(weights)
        for group, indices in enumerate(groups.values()):
            inputs = sorted({instructions[i].i_in for i in indices})
            outputs = sorted({instructions[i].i_out for i in indices})
            cells = tuple(
                tuple(
                    tuple(
                        i
                        for i in indices
                        if instructions[i].i_in == src and instructions[i].i_out == dst
                    )
                    for dst in outputs
                )
                for src in inputs
            )
            plans.append(
                (
                    tuple(
                        linear.irreps_in[i].mul * (getattr(linear, "f_in", None) or 1)
                        for i in inputs
                    ),
                    tuple(
                        linear.irreps_out[i].mul * (getattr(linear, "f_out", None) or 1)
                        for i in outputs
                    ),
                    cells,
                    indices[0],
                )
            )
            for index in indices:
                path_groups[index] = group
        self.plans = tuple(plans)
        self.path_groups = tuple(path_groups)
        self.blocks = torch.nn.ModuleList(
            SigmaReparam(matrix) for matrix in self.matrices(weights)
        )

    def matrices(self, weights):
        """Assemble multiplicity-space operators, without magnetic components."""
        scaled = tuple(
            weight * scale for weight, scale in zip(weights, self.path_scales)
        )
        matrices = []
        for rows, columns, cells, first in self.plans:
            if len(rows) == len(columns) == len(cells[0][0]) == 1:
                matrices.append(scaled[first])
                continue
            blocks = []
            for height, row in zip(rows, cells):
                parts = []
                for width, indices in zip(columns, row):
                    if indices:
                        value = scaled[indices[0]]
                        for index in indices[1:]:
                            value = value + scaled[index]
                    else:
                        value = weights[first].new_zeros(
                            (*weights[first].shape[:-2], height, width)
                        )
                    parts.append(value)
                blocks.append(torch.cat(parts, dim=-1))
            matrices.append(torch.cat(blocks, dim=-2))
        return tuple(matrices)

    def forward(self, weights):
        """Scale each instruction by its complete channel block's gain.

        Parameters
        ----------
        weights : sequence of torch.Tensor
            Instruction matrices in the constructor's order.

        Returns
        -------
        tuple of torch.Tensor
            Scaled instruction matrices with unchanged shapes.
        """
        factors = [
            block.factor(matrix)
            for block, matrix in zip(self.blocks, self.matrices(weights))
        ]
        return tuple(
            weight * factors[group][..., None, None]
            for weight, group in zip(weights, self.path_groups)
        )

    @torch.no_grad()
    def update(self, weights, iterations=1):
        """Update each channel block's singular vectors.

        Parameters
        ----------
        weights : sequence of torch.Tensor
            Current instruction matrices in the constructor's order.
        iterations : int, optional
            Number of power iterations. Defaults to one.
        """
        for block, matrix in zip(self.blocks, self.matrices(weights)):
            block.update(matrix, iterations)
