"""Wigner-D matrices for alignment with the y axis."""

import math

import torch
from e3nn import o3

from ..ops import resolve_backend
from ..ops.precision import validate_module_precision
from ..ops.torch.o2 import wigner as torch_kernel


class WignerD(torch.nn.Module):
    """Construct Wigner-D matrices that align vectors with the y axis.

    Parameters
    ----------
    mmax : int
        Largest local O(2) order retained in the local matrix axis.
    lmax : int
        Largest global O(3) degree represented by the matrices.
    method : {"auto", "quaternion", "recursive", "generator"}, optional
        ``"auto"`` uses direct quaternion polynomials on the CUDA backend
        and recursive contractions on Torch. ``"generator"`` uses packed
        degree recurrence and rotation-generator derivatives on CUDA, and
        recursive contractions otherwise.
    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        CPU inputs always use Torch operations.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import o2
    >>> wigner = o2.WignerD(mmax=2, lmax=2, method="recursive")
    >>> vectors = torch.tensor([[1.0, 2.0, 3.0], [0.0, 1.0, 0.0]])
    >>> wigner.forward_packed(vectors).shape
    torch.Size([2, 35])
    >>> [matrix.shape for matrix in wigner.matrix_blocks(vectors)]
    [torch.Size([2, 1, 1]), torch.Size([2, 3, 3]), torch.Size([2, 5, 5])]
    """

    geometry_precision = True

    def __init__(
        self,
        mmax: int,
        lmax: int,
        *,
        method: str = "auto",
        backend: str | None = None,
    ) -> None:
        backend = resolve_backend(backend)
        super().__init__()

        if not isinstance(lmax, int):
            raise TypeError("lmax must be an integer.")
        if not isinstance(mmax, int):
            raise TypeError("mmax must be an integer.")
        if lmax < 0:
            raise ValueError("lmax must be non-negative.")
        if not 0 <= mmax <= lmax:
            raise ValueError("mmax must satisfy 0 <= mmax <= lmax.")
        if method not in ("auto", "quaternion", "recursive", "generator"):
            raise ValueError("method must be auto, quaternion, recursive or generator.")

        self.mmax = mmax
        self.lmax = lmax
        self.method = method
        self.backend = backend

        for l in range(2, self.lmax + 1):
            self.register_buffer(
                f"cg_{l}",
                o3.wigner_3j(1, l - 1, l, dtype=torch.float64),
                persistent=False,
            )

        local_indices = []
        inverse_scale = []
        for m in range(mmax + 1):
            for signed_m in (0,) if m == 0 else (m, -m):
                for l in range(m, lmax + 1):
                    local_indices.append(l**2 + l + signed_m)
                    inverse_scale.append(
                        math.sqrt((2 * l + 1) / (2 * min(l, mmax) + 1))
                    )
        self.register_buffer(
            "local_indices",
            torch.tensor(local_indices, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "inverse_scale",
            torch.tensor(inverse_scale, dtype=torch.float64).view(1, 1, -1),
            persistent=False,
        )
        local_rows = {index: row for row, index in enumerate(local_indices)}
        dense_indices, packed_indices = [], []
        dim = (lmax + 1) ** 2
        for l in range(lmax + 1):
            offset = l * (4 * l**2 - 1) // 3
            for row in range(2 * l + 1):
                if abs(row - l) <= mmax:
                    for column in range(2 * l + 1):
                        dense_indices.append(
                            local_rows[l**2 + row] * dim + l**2 + column
                        )
                        packed_indices.append(offset + row * (2 * l + 1) + column)
        self.register_buffer(
            "_dense_indices",
            torch.tensor(dense_indices, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_packed_indices",
            torch.tensor(packed_indices, dtype=torch.long),
            persistent=False,
        )

    def forward(self, vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Build both rotation directions for a batch of vectors.

        Parameters
        ----------
        vectors : torch.Tensor
            Three-dimensional vectors with shape ``(batch, 3)``. Their
            magnitudes do not affect the resulting frame.

        Returns
        -------
        wigner : torch.Tensor
            Global-to-local matrix with shape
            ``(batch, local_dim, (lmax + 1)**2)``.
        wigner_inv : torch.Tensor
            Local-to-global matrix with shape
            ``(batch, (lmax + 1)**2, local_dim)``. Truncated degrees include
            the variance-preserving inverse scale.
        """
        validate_module_precision(self, (vectors,))
        return torch_kernel.dense(self, vectors)

    def forward_packed(self, vectors: torch.Tensor, *, method=None) -> torch.Tensor:
        """Construct packed degree matrices without local-order truncation.

        Parameters
        ----------
        vectors : torch.Tensor
            Nonzero vectors with shape ``(batch, 3)``.
        method : {"auto", "quaternion", "recursive", "generator"}, optional
            Override the construction method for this call.

        Returns
        -------
        torch.Tensor
            Matrices in increasing degree order, flattened to
            ``(batch, sum((2*l+1)**2 for l in range(lmax+1)))``.
        """
        from ..ops.common.wigner import wigner_D

        return wigner_D(
            self, vectors, backend=getattr(self, "backend", "torch"), method=method
        )

    def matrix_blocks(
        self, vectors: torch.Tensor, *, method=None
    ) -> list[torch.Tensor]:
        """Return one rotation matrix per degree.

        Parameters
        ----------
        vectors : torch.Tensor
            Nonzero vectors with shape ``(batch, 3)``.
        method : {"auto", "quaternion", "recursive", "generator"}, optional
            Override the construction method for this call.

        Returns
        -------
        list of torch.Tensor
            Degree-l matrices with shape ``(batch, 2*l+1, 2*l+1)``, in
            increasing degree order.
        """
        if vectors.ndim != 2 or vectors.shape[-1] != 3:
            raise ValueError("vectors must have shape (batch, 3).")
        packed = self.forward_packed(vectors, method=method)
        return [
            block.view(vectors.size(0), 2 * l + 1, 2 * l + 1)
            for l, block in enumerate(
                packed.split([(2 * l + 1) ** 2 for l in range(self.lmax + 1)], dim=1)
            )
        ]

    def from_matrix(self, rotation: torch.Tensor) -> list[torch.Tensor]:
        """Return degree-wise Wigner matrices from proper rotation matrices.

        Parameters
        ----------
        rotation : torch.Tensor
            Proper rotation matrices of shape ``(batch, 3, 3)``.
        """
        validate_module_precision(self, (rotation,))
        return torch_kernel.from_matrix(self, rotation)

    def extra_repr(self) -> str:
        return f"mmax={self.mmax}, lmax={self.lmax}"
