"""Plane projection and analytic detracing in Cartesian storage."""

from fractions import Fraction
from functools import lru_cache

import torch

from ..co3.symmetric import symmetric_basis
from ..ops import resolve_backend
from ..ops.precision import validate_module_precision, validate_precision
from ..ops.torch.co2 import projection as torch_kernel


def plane_projector(direction, *, backend=None):
    """Return the orthogonal projector perpendicular to a unit direction.

    Parameters
    ----------
    direction : torch.Tensor
        Unit vectors of shape ``(..., 3)``. Normalization is not performed.
    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.

    Returns
    -------
    torch.Tensor
        Matrices ``I - n n.T`` of shape ``(..., 3, 3)``.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import co2
    >>> co2.plane_projector(torch.tensor([0., 0., 1.])).diagonal().tolist()
    [1.0, 1.0, 0.0]
    """
    backend = resolve_backend(backend)
    if direction.shape[-1] != 3:
        raise ValueError("Directions must have trailing size 3.")
    validate_precision((direction,))
    if backend == "cuda" and direction.is_cuda:
        from ..ops.cuda.co2 import projection as cuda_kernel

        return cuda_kernel.plane_projector(direction)
    return torch_kernel.plane_projector(direction)


@lru_cache(maxsize=None)
def detracing_coefficients(rank):
    """Return coefficients of the averaged planar STF projection."""
    if not isinstance(rank, int) or rank < 0:
        raise ValueError("rank must be a non-negative integer.")
    value = Fraction(1)
    result = [1.0]
    for k in range(1, rank // 2 + 1):
        value *= -Fraction((rank - 2 * k + 2) * (rank - 2 * k + 1), 4 * k * (rank - k))
        result.append(float(value))
    return tuple(result)


@lru_cache(maxsize=None)
def detracing_basis(rank):
    """Return CPU float64 embedding and single-trace coefficients."""
    bases = []
    for degree in range(rank, -1, -2):
        data = symmetric_basis(degree)
        basis = torch.eye(data["norm"].numel(), dtype=torch.float64, device="cpu")
        bases.append(basis[data["indices"]] / data["norm"])
    data = {"basis": bases[0]}
    for k, (upper, lower) in enumerate(zip(bases[:-1], bases[1:])):
        degree = rank - 2 * k
        data[f"trace_{k}"] = torch.einsum(
            "abic,ij->abjc", upper.reshape(3, 3, 3 ** (degree - 2), -1), lower
        )
    return data


class PlaneProjector(torch.nn.Module):
    """Project every Cartesian index into a plane.

    Parameters
    ----------
    rank : int
        Non-negative Cartesian tensor rank. Tensors need not be symmetric.

    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        CPU tensors use Torch.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import co2
    >>> plane = torch.diag(torch.tensor([1., 0., 1.]))
    >>> result = co2.PlaneProjector(2)(torch.eye(3).flatten(), plane)
    >>> result.reshape(3, 3).diagonal().tolist()
    [1.0, 0.0, 1.0]
    """

    def __init__(self, rank, *, backend=None):
        backend = resolve_backend(backend)
        super().__init__()
        self.backend = backend
        if not isinstance(rank, int) or rank < 0:
            raise ValueError("rank must be a non-negative integer.")
        self.rank = rank
        self.dim = 3**rank

    def forward(self, tensor, plane):
        """Project (..., 3**rank) tensors using (..., 3, 3) plane matrices.

        Leading dimensions broadcast. For (edge, channel, 3**rank) tensors,
        pass plane matrices of shape (edge, 1, 3, 3).
        """
        validate_module_precision(self, (tensor, plane))
        if tensor.shape[-1] != self.dim or plane.shape[-2:] != (3, 3):
            raise ValueError("Tensor or plane has an incorrect trailing shape.")
        if getattr(self, "backend", "torch") == "cuda" and tensor.is_cuda:
            from ..ops.cuda.co2 import projection as cuda_kernel

            return cuda_kernel.project(self, tensor, plane)
        return torch_kernel.project(self, tensor, plane)

    def extra_repr(self):
        return f"rank={self.rank}"


class PlanarDetracer(torch.nn.Module):
    """Remove traces of symmetric tensors already projected into a plane.

    Parameters
    ----------
    rank : int
        Non-negative Cartesian tensor rank.
    dtype : torch.dtype, optional
        Buffer dtype. Defaults to the current floating-point dtype.
    device : torch.device or str, optional
        Buffer device. Defaults to CPU.
    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        CPU tensors use Torch.

    Notes
    -----
    Inputs must be symmetric and transverse to the plane normal. This
    operator does not project indices or symmetrize arbitrary inputs.
    The explicit matrix uses 3**(2*rank) entries per plane. Its coefficients
    are those of the two-dimensional symmetric trace-free projection [#planar-stf]_.

    References
    ----------
    .. [#planar-stf] V. T. Toth and S. G. Turyshev, "Efficient trace-free decomposition
       of symmetric tensors of arbitrary rank", 2022, Eq. (38).
       https://arxiv.org/abs/2109.11743

    Examples
    --------
    >>> import torch
    >>> from equivariantx import co2
    >>> plane = torch.diag(torch.tensor([1., 0., 1.]))
    >>> tensor = torch.diag(torch.tensor([1., 0., 0.])).flatten()
    >>> result = co2.PlanarDetracer(2)(tensor, plane)
    >>> result.reshape(3, 3).diagonal().tolist()
    [0.5, 0.0, -0.5]
    """

    def __init__(self, rank, *, dtype=None, device=None, backend=None):
        backend = resolve_backend(backend, device)
        super().__init__()
        self.backend = backend
        self.coefficients = detracing_coefficients(rank)
        if dtype is not None and not dtype.is_floating_point:
            raise TypeError("dtype must be a real floating-point dtype.")
        self.rank = rank
        self.dim = 3**rank
        device = "cpu" if device is None else device
        self.register_buffer(
            "identity",
            torch.eye(self.dim, dtype=dtype or torch.get_default_dtype(), device=device)
            if rank < 2
            else torch.empty(
                0, dtype=dtype or torch.get_default_dtype(), device=device
            ),
            persistent=False,
        )
        if rank >= 2:
            for name, value in detracing_basis(rank).items():
                self.register_buffer(
                    name, value.to(self.identity).clone(), persistent=False
                )
            self.register_buffer(
                "trace_identity",
                torch.eye(
                    self.basis.shape[1], dtype=self.identity.dtype, device=device
                ),
                persistent=False,
            )

    def matrix(self, plane):
        """Return (..., 3**rank, 3**rank) detracing matrices for (..., 3, 3) planes."""
        if plane.shape[-2:] != (3, 3):
            raise ValueError("Plane matrices must have trailing shape (3, 3).")
        validate_module_precision(self, (plane,))
        return torch_kernel.matrix(self, plane)

    def forward(self, tensor, plane):
        """Detrace (..., 3**rank) tensors using broadcastable (..., 3, 3) planes."""
        validate_module_precision(self, (tensor, plane))
        if tensor.shape[-1] != self.dim:
            raise ValueError("Tensor has an incorrect trailing size.")
        if plane.shape[-2:] != (3, 3):
            raise ValueError("Plane matrices must have trailing shape (3, 3).")
        if getattr(self, "backend", "torch") == "cuda" and tensor.is_cuda:
            from ..ops.cuda.co2 import projection as cuda_kernel

            return cuda_kernel.detrace(self, tensor, plane)
        return torch_kernel.detrace(self, tensor, plane)

    def extra_repr(self):
        return f"rank={self.rank}"

    def _apply(self, fn, recurse=True):
        dtype = self.identity.dtype
        super()._apply(fn, recurse)
        if (
            self.rank >= 2
            and torch.finfo(self.identity.dtype).eps < torch.finfo(dtype).eps
        ):
            for name, value in detracing_basis(self.rank).items():
                getattr(self, name).copy_(value.to(self.identity))
        return self
